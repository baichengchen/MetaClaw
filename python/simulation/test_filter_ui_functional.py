"""End-to-end UI functional check for the Filter Designer (no browser).

Exercises the same surface the web page uses, via the Flask test client
(mirroring test_web_api_input_validation.py / conftest.py auth-bypass setup):

1. POST /api/filter/design with the flagship demo spec; saves the returned
   layout SVG and the full YAML payload under output/filter_demo/ui_check/.
   (The API returns S-parameter *arrays*, not a rendered chart image — the
   chart is drawn client-side — so a chart PNG is rendered locally from the
   returned arrays with matplotlib and saved as an inspection artifact.)
2. GET /filter HTML hygiene: CSP nonce resolved, inert YAML codec then
   control-auth.js before all controllers, zero innerHTML/insertAdjacentHTML/document.write/inline-handler
   occurrences (same regexes as test_template_dom_xss.py).
3. POST /api/filter/export dxf + s2p; the s2p content round-trips through
   touchstone_utils.parse_touchstone.
4. Natural-language design path parses order/f0 correctly.
5. Layout sanity: SVG viewBox matches geometry board dims within 1%, and a
   matplotlib rasterization of the geometry polygons stays inside the board.
"""

from __future__ import annotations

from metaclaw_core import yaml_io
import math
import re
import sys
import unittest
from pathlib import Path
from unittest.mock import patch


HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import app
import touchstone_utils


def yaml_body(response):
    assert response.mimetype == "application/yaml"
    return yaml_io.loads(response.data)


OUT_DIR = HERE.parent.parent / "output" / "filter_demo" / "ui_check"

DEMO_SPEC = {
    "f0_hz": 2.44e9,
    "bw_hz": 2.0e8,
    "order": 4,
    "return_loss_db": 20.0,
    "tx_zeros": [1.8, -1.8],
    "topology": "folded",
    "technology": "microstrip_open_loop",
}

NL_TEXT = "six pole filter at 3.5 GHz with 300 MHz bandwidth, 22 dB return loss"
HYDRA_SPEC = {
    "f0_hz": 2.44e9,
    "bw_hz": 2.0e8,
    "order": 6,
    "return_loss_db": 20.0,
    "tx_zeros": [-2.4, -1.35, 1.55, 2.8],
    "topology": "parallel_3x2_6",
    "technology": "lumped",
    "cross_couplings": [
        {"nodes": [2, 4], "value": 0.2838156675243346},
        {"nodes": [2, 6], "value": -0.2034286500669322},
        {"nodes": [4, 6], "value": -0.5720057886111216},
    ],
}

# Same patterns test_template_dom_xss.py enforces on template sources; here
# they are applied to the *rendered* /filter output.
UNSAFE_HTML_APIS = re.compile(
    r"\b(?:innerHTML|outerHTML)\b|\binsertAdjacentHTML\b|\bdocument\.write\b"
)
INLINE_EVENT_ATTRIBUTE = re.compile(r"\bon[a-z][a-z0-9_-]*\s*=\s*['\"]", re.IGNORECASE)
SCRIPT_TAG = re.compile(r"<script\b(?P<attributes>[^>]*)>", re.IGNORECASE)


class FilterDesignerUiFunctionalCheck(unittest.TestCase):
    """One shared design run; every check reads from the saved payload."""

    design: dict

    @classmethod
    def setUpClass(cls) -> None:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        cls.client = app.app.test_client()
        response = cls.client.post("/api/filter/design", data=yaml_io.dumps({"spec": DEMO_SPEC}), content_type="application/yaml")
        assert response.status_code == 200, response.get_data(as_text=True)
        cls.design = yaml_body(response)
        # Artifact 1: full YAML payload.
        (OUT_DIR / "response.yaml").write_text(
            yaml_io.dumps(cls.design), encoding="utf-8"
        )
        # Artifact 2: layout SVG exactly as returned by the API.
        (OUT_DIR / "layout_from_api.svg").write_text(
            cls.design["svg"], encoding="utf-8"
        )

    # ------------------------------------------------------------------ 1
    def test_design_demo_spec_returns_full_payload(self) -> None:
        data = self.design
        self.assertTrue(data["ok"])
        for key in ("coupling_matrix", "response", "ideal_response", "geometry",
                    "svg", "design_log", "couplings"):
            self.assertIn(key, data, key)
        self.assertEqual(len(data["coupling_matrix"]), DEMO_SPEC["order"] + 2)
        self.assertTrue(str(data["svg"]).lstrip().startswith("<svg"))
        self.assertEqual(data["geometry"]["schema"], "metaclaw.filter-geometry/1.0")
        # Mid-band ideal |S21| ~ 0 dB, and the spec RL is met in-band on the
        # ideal curve (sanity that the arrays sent to the chart are physical).
        ideal = data["ideal_response"]
        f = ideal["f_hz"]
        s21 = ideal["s21_db"]
        s11 = ideal["s11_db"]
        mid = min(range(len(f)), key=lambda i: abs(f[i] - DEMO_SPEC["f0_hz"]))
        self.assertGreater(s21[mid], -0.05)
        f0, bw = DEMO_SPEC["f0_hz"], DEMO_SPEC["bw_hz"]
        in_band = [i for i, fi in enumerate(f)
                   if f0 - 0.49 * bw <= fi <= f0 + 0.49 * bw]
        self.assertTrue(in_band)
        worst_rl = max(s11[i] for i in in_band)
        self.assertLess(worst_rl, -19.5, f"in-band |S11| max {worst_rl} dB")
        self.assertTrue((OUT_DIR / "response.yaml").stat().st_size > 1000)
        self.assertTrue((OUT_DIR / "layout_from_api.svg").stat().st_size > 200)

    # ------------------------------------------------------------------ 2
    def test_filter_page_html_hygiene(self) -> None:
        response = self.client.get("/filter")
        self.assertEqual(response.status_code, 200)
        html = response.get_data(as_text=True)
        self.assertIn("MetaClaw Filter Designer", html)
        # CSP nonce placeholders must be resolved in the rendered output.
        self.assertNotIn("{{ csp_nonce }}", html)
        self.assertNotIn("{{csp_nonce}}", html)
        # Every script/style tag carries a real nonce attribute.
        for match in SCRIPT_TAG.finditer(html):
            self.assertIn("nonce=", match.group("attributes"), match.group(0))
        # The inert codec precedes authentication; every controller follows it.
        scripts = list(SCRIPT_TAG.finditer(html))
        self.assertGreaterEqual(len(scripts), 2)
        self.assertIn('src="/static/yaml-data.js"', scripts[0].group("attributes"))
        self.assertIn('src="/static/control-auth.js"', scripts[1].group("attributes"))
        # Zero unsafe sinks / inline handlers in the rendered output.
        self.assertEqual(UNSAFE_HTML_APIS.findall(html), [])
        self.assertEqual(INLINE_EVENT_ATTRIBUTE.findall(html), [])

    # ------------------------------------------------------------------ 3
    def test_export_dxf(self) -> None:
        response = self.client.post(
            "/api/filter/export",
            data=yaml_io.dumps({"geometry": self.design["geometry"], "format": "dxf"}), content_type="application/yaml",
        )
        self.assertEqual(response.status_code, 200, response.get_data(as_text=True))
        data = yaml_body(response)
        self.assertEqual(data["filename"], "filter_geometry.dxf")
        self.assertIn("LWPOLYLINE", data["content"])
        self.assertIn("EOF", data["content"])
        (OUT_DIR / "filter_geometry.dxf").write_text(
            data["content"], encoding="ascii"
        )

    def test_export_s2p_round_trips_via_touchstone_utils(self) -> None:
        design_response = self.design["response"]
        response = self.client.post(
            "/api/filter/export",
            data=yaml_io.dumps({"response": design_response, "format": "s2p"}), content_type="application/yaml",
        )
        self.assertEqual(response.status_code, 200, response.get_data(as_text=True))
        data = yaml_body(response)
        self.assertEqual(data["filename"], "filter_response.s2p")
        content = data["content"]
        (OUT_DIR / "filter_response.s2p").write_text(content, encoding="ascii")

        parsed = touchstone_utils.parse_touchstone(content, is_content=True)
        self.assertEqual(parsed["n_ports"], 2)
        self.assertEqual(parsed["parse_errors"], [])
        self.assertTrue(parsed["parse_complete"])
        n = len(design_response["f_hz"])
        self.assertEqual(parsed["n_points"], n)
        for f_parsed, f_orig in zip(parsed["freq_hz"], design_response["f_hz"]):
            self.assertAlmostEqual(f_parsed / f_orig, 1.0, places=9)
        # Complex round-trip: parser rounds RI to 6 decimals, design arrays
        # to 8 — allow 1e-5.
        for key_re, key_im, parsed_re, parsed_im in (
            ("s11_re", "s11_im", "S11_real", "S11_imag"),
            ("s21_re", "s21_im", "S21_real", "S21_imag"),
        ):
            max_err = max(
                max(abs(a - b) for a, b in zip(parsed[parsed_re], design_response[key_re])),
                max(abs(a - b) for a, b in zip(parsed[parsed_im], design_response[key_im])),
            )
            self.assertLess(max_err, 1e-5, f"{key_re}/{key_im} round-trip error {max_err}")

    # ------------------------------------------------------------------ 4
    def test_natural_language_spec_parses_order_and_f0(self) -> None:
        response = self.client.post("/api/filter/design", data=yaml_io.dumps({"text": NL_TEXT}), content_type="application/yaml")
        self.assertEqual(response.status_code, 200, response.get_data(as_text=True))
        spec = yaml_body(response)["spec"]
        self.assertEqual(spec["order"], 6)
        self.assertEqual(spec["f0_hz"], 3.5e9)
        self.assertEqual(spec["bw_hz"], 3.0e8)
        self.assertEqual(spec["return_loss_db"], 22.0)

    def test_hydra_circuit_only_surface_and_touchstone_export(self) -> None:
        response = self.client.post("/api/filter/design", data=yaml_io.dumps({"spec": HYDRA_SPEC}), content_type="application/yaml")
        self.assertEqual(response.status_code, 200, response.get_data(as_text=True))
        design = yaml_body(response)
        self.assertIsNone(design["geometry"])
        self.assertIsNone(design["svg"])
        self.assertTrue(design["evidence"]["circuit_exact"])
        self.assertEqual(design["evidence"]["full_wave_validation"], "not_run")
        self.assertTrue(
            design["evidence"]["cascade_negative_control"]["expected_failure_observed"]
        )
        self.assertEqual(
            design["network"]["graph"]["node_labels"],
            ["S", "Ax", "Ay", "Bx", "By", "Cx", "Cy", "L"],
        )

        exported = self.client.post(
            "/api/filter/export",
            data=yaml_io.dumps({"response": design["response"], "format": "s2p"}), content_type="application/yaml",
        )
        self.assertEqual(exported.status_code, 200, exported.get_data(as_text=True))
        parsed = touchstone_utils.parse_touchstone(
            yaml_body(exported)["content"], is_content=True
        )
        self.assertTrue(parsed["parse_complete"])
        self.assertEqual(parsed["n_ports"], 2)
        self.assertEqual(parsed["n_points"], len(design["response"]["f_hz"]))

    def test_hydra_r3d_product_generate_validate_and_page_contract(self) -> None:
        hydra = self.client.post("/api/filter/design", data=yaml_io.dumps({"spec": HYDRA_SPEC}), content_type="application/yaml")
        self.assertEqual(hydra.status_code, 200, hydra.get_data(as_text=True))
        self.assertTrue(yaml_body(hydra)["evidence"]["circuit_exact"])

        with patch.object(
            app,
            "_start_action_job",
            side_effect=AssertionError("R3D UI flow must not queue a solver"),
        ), patch.object(
            app.subprocess,
            "Popen",
            side_effect=AssertionError("R3D UI flow must not launch a process"),
        ):
            generated = self.client.post(
                "/api/filter/hydra-r3d/generate",
                data=yaml_io.dumps({"profile": "hydra-r3d-xband-v1"}), content_type="application/yaml",
            )
        self.assertEqual(generated.status_code, 201, generated.get_data(as_text=True))
        record = yaml_body(generated)
        validated = self.client.post(
            f"/api/filter/hydra-r3d/{record['artifact_id']}/validate-construction",
            data=yaml_io.dumps({"geometry_sha256": record["design"]["geometry_sha256"]}), content_type="application/yaml",
        )
        self.assertEqual(validated.status_code, 200, validated.get_data(as_text=True))
        evidence = yaml_body(validated)
        self.assertTrue(evidence["construction"]["passed"])
        self.assertEqual(evidence["stage"]["stage"], "construction_validated")
        self.assertEqual(evidence["fullwave_action"]["state"], "not_run")

        page = self.client.get("/filter")
        self.assertEqual(page.status_code, 200)
        html = page.get_data(as_text=True)
        self.assertIn('id="r3dCard" hidden', html)
        self.assertIn('data-ui-action="r3d-generate"', html)
        self.assertIn('data-ui-action="r3d-validate"', html)
        self.assertIn('data-ui-action="r3d-export"', html)
        self.assertIn('id="r3dFullwaveBtn" disabled', html)
        self.assertIn("function renderHydraR3dDiagram(r3d)", html)
        self.assertIn("document.createElementNS(SVG_NS, tag)", html)
        self.assertNotRegex(html, UNSAFE_HTML_APIS)

    # ------------------------------------------------------------------ 5
    def test_svg_viewbox_matches_board_dims(self) -> None:
        svg = self.design["svg"]
        board = self.design["geometry"]["board"]
        match = re.search(
            r'viewBox="([-\d.eE]+)\s+([-\d.eE]+)\s+([-\d.eE]+)\s+([-\d.eE]+)"', svg
        )
        self.assertIsNotNone(match, "SVG has no viewBox")
        x0, y0, vw, vl = (float(g) for g in match.groups())
        self.assertEqual((x0, y0), (0.0, 0.0))
        self.assertLess(abs(vw - board["w_mm"]) / board["w_mm"], 0.01,
                        f"viewBox width {vw} vs board {board['w_mm']}")
        self.assertLess(abs(vl - board["l_mm"]) / board["l_mm"], 0.01,
                        f"viewBox height {vl} vs board {board['l_mm']}")
        # Physical size attributes should agree too (1 unit = 1 mm).
        size = re.search(r'width="([\d.]+)mm"\s+height="([\d.]+)mm"', svg)
        self.assertIsNotNone(size, "SVG has no mm width/height")
        self.assertAlmostEqual(float(size.group(1)), vw, places=3)
        self.assertAlmostEqual(float(size.group(2)), vl, places=3)

    def test_matplotlib_rasterization_of_geometry_and_response(self) -> None:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.patches import Polygon as MplPolygon

        geom = self.design["geometry"]
        bw_mm = float(geom["board"]["w_mm"])
        bl_mm = float(geom["board"]["l_mm"])

        # Every polygon vertex must lie on the board (tiny numeric epsilon).
        eps = 1e-6
        fig, ax = plt.subplots(figsize=(max(bw_mm, 1) / 10.0, max(bl_mm, 1) / 10.0))
        for shape in geom["shapes"]:
            pts = shape["points_mm"]
            self.assertGreaterEqual(len(pts), 3, shape["id"])
            for x, y in pts:
                self.assertGreaterEqual(x, -eps, f"{shape['id']} x={x}")
                self.assertLessEqual(x, bw_mm + eps, f"{shape['id']} x={x}")
                self.assertGreaterEqual(y, -eps, f"{shape['id']} y={y}")
                self.assertLessEqual(y, bl_mm + eps, f"{shape['id']} y={y}")
            ax.add_patch(MplPolygon(pts, closed=True, facecolor="#23262b"))
        ax.set_xlim(0, bw_mm)
        ax.set_ylim(0, bl_mm)
        ax.set_aspect("equal")
        ax.set_title(
            f"Rasterized geometry ({bw_mm:.2f} x {bl_mm:.2f} mm board)",
            fontsize=8,
        )
        fig.savefig(OUT_DIR / "layout_render.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
        self.assertGreater((OUT_DIR / "layout_render.png").stat().st_size, 1000)

        # Rendered response chart from the API arrays (the API itself returns
        # arrays, not an image; this PNG is a locally rendered artifact).
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for curves, style, label in (
            (self.design["ideal_response"], "--", "ideal (lossless)"),
            (self.design["response"], "-", "realized estimate"),
        ):
            f_ghz = [f / 1e9 for f in curves["f_hz"]]
            ax.plot(f_ghz, curves["s21_db"], style, label=f"S21 {label}")
            ax.plot(f_ghz, curves["s11_db"], style, alpha=0.6, label=f"S11 {label}")
        ax.axhline(-DEMO_SPEC["return_loss_db"], color="gray", lw=0.8)
        ax.set_xlabel("Frequency (GHz)")
        ax.set_ylabel("dB")
        ax.set_ylim(-80, 5)
        ax.legend(fontsize=7)
        ax.set_title("Filter Designer API response (rendered locally)", fontsize=9)
        fig.savefig(OUT_DIR / "response_chart.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
        self.assertGreater((OUT_DIR / "response_chart.png").stat().st_size, 1000)


if __name__ == "__main__":
    # Standalone runs (no conftest.py): apply the same explicit test-auth
    # configuration the repo's root conftest applies under pytest.
    app.app.config.update(TESTING=True, METACLAW_ALLOW_TEST_AUTH_BYPASS=True)
    unittest.main(verbosity=2)
