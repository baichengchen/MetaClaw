from __future__ import annotations

import sys
import unittest
from metaclaw_core import yaml_io
from pathlib import Path
from unittest.mock import patch


HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import app


def _yaml_body(response):
    assert response.mimetype == "application/yaml"
    return yaml_io.loads(response.data)


OBJECT_BODY_ROUTES = (
    "/api/simir/apply-material-repair",
    "/api/simir/apply-terminal-repair",
    "/api/simir/accept-repair",
    "/api/simir/accept-material-repair",
    "/api/touchstone",
    "/api/calc",
    "/api/paper-to-twin",
    "/api/attach-measurements",
    "/api/design-iteration/run",
    "/api/fabrication/export",
    "/api/fabrication/print",
    "/api/twin-export",
    "/api/filter/design",
    "/api/filter/export",
    "/api/filter/validate-hfss",
)


class WebApiInputValidationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.client = app.app.test_client()

    def test_mutating_yaml_routes_reject_array_bodies_consistently(self) -> None:
        for route in OBJECT_BODY_ROUTES:
            with self.subTest(route=route):
                response = self.client.post(route, data="[]", content_type="application/yaml")
                self.assertEqual(response.status_code, 400, response.get_data(as_text=True))
                self.assertEqual(
                    _yaml_body(response),
                    {"success": False, "error": "A YAML mapping is required."},
                )

    def test_mutating_yaml_routes_reject_malformed_documents_consistently(self) -> None:
        for route in OBJECT_BODY_ROUTES:
            with self.subTest(route=route):
                response = self.client.post(
                    route,
                    data=b"{not-yaml",
                    content_type="application/yaml",
                )
                self.assertEqual(response.status_code, 400, response.get_data(as_text=True))
                self.assertEqual(_yaml_body(response)["code"], "invalid_yaml")

    def test_mutating_yaml_routes_reject_old_json_media_type(self) -> None:
        for route in OBJECT_BODY_ROUTES:
            with self.subTest(route=route):
                response = self.client.post(route, json={})
                self.assertEqual(response.status_code, 415)
                self.assertEqual(_yaml_body(response)["code"], "unsupported_media_type")

    def test_calculator_and_touchstone_validate_field_types(self) -> None:
        import rf_calc

        self.assertEqual(
            self.client.post("/api/calc", data=yaml_io.dumps({"query": []}), content_type="application/yaml").status_code,
            422,
        )
        self.assertEqual(
            self.client.post(
                "/api/calc",
                data=yaml_io.dumps({"calculator": next(iter(rf_calc.CALCULATORS)), "params": []}), content_type="application/yaml",
            ).status_code,
            422,
        )
        self.assertEqual(
            self.client.post("/api/touchstone", data=yaml_io.dumps({"content": []}), content_type="application/yaml").status_code,
            422,
        )

    def test_unexpected_calculator_failure_does_not_leak_exception_details(self) -> None:
        from simulation import rf_calc

        def fail(**_kwargs):
            raise RuntimeError("secret path C:\\private\\solver")

        with patch.dict(rf_calc.CALCULATORS['free_space_path_loss'], {'fn': fail}):
            response = self.client.post(
                "/api/calc",
                data=yaml_io.dumps({"calculator": "free_space_path_loss", "params": {"freq_ghz": 5.8, "distance_m": 100}}), content_type="application/yaml",
            )

        self.assertEqual(response.status_code, 500)
        self.assertEqual(_yaml_body(response)["error"], "RF calculation failed unexpectedly.")
        self.assertNotIn("private", response.get_data(as_text=True))


if __name__ == "__main__":
    unittest.main()
